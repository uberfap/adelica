//! Exact lower-bound witnesses for fixed-anchor placement. See
//! docs/anchored-certificates.md for the two independent inequalities.

use super::exact::Work;
use super::{
    Arena, CircuitError, ExpressionLimits, InvariantError, InvariantLimits, NodeId, Op, SiteId,
};
use std::fmt;

/// A reduced signed fraction with a positive i128 denominator.
///
/// The verifier uses checked, cross-cancelled arithmetic. Some valid exact
/// witnesses may exceed its fixed-width rational representation.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CertificateRational {
    numerator: i128,
    denominator: i128,
}

impl CertificateRational {
    /// Exactly zero.
    pub const ZERO: Self = Self::integer(0);
    /// Exactly one.
    pub const ONE: Self = Self::integer(1);

    /// Wrap an exact integer without performing arithmetic.
    pub const fn integer(numerator: i128) -> Self {
        Self {
            numerator,
            denominator: 1,
        }
    }

    /// Construct a reduced fraction. The supplied denominator must be positive.
    pub fn new(numerator: i128, denominator: i128) -> Check<Self> {
        if denominator <= 0 {
            return Err(AnchoredCertificateError::InvalidDenominator);
        }
        let g = gcd(numerator.unsigned_abs(), denominator as u128) as i128;
        Ok(Self {
            numerator: numerator / g,
            denominator: denominator / g,
        })
    }

    /// Signed numerator in lowest terms.
    pub const fn numerator(self) -> i128 {
        self.numerator
    }

    /// Positive denominator in lowest terms.
    pub const fn denominator(self) -> i128 {
        self.denominator
    }

    fn add(self, other: Self) -> Check<Self> {
        self.combine(other, false)
    }

    fn sub(self, other: Self) -> Check<Self> {
        self.combine(other, true)
    }

    fn combine(self, other: Self, subtract: bool) -> Check<Self> {
        let g = gcd(self.denominator as u128, other.denominator as u128) as i128;
        let l = mul(self.numerator, other.denominator / g)?;
        let r = mul(other.numerator, self.denominator / g)?;
        let n = if subtract {
            l.checked_sub(r)
        } else {
            l.checked_add(r)
        }
        .ok_or(AnchoredCertificateError::RationalOverflow)?;
        // Cancel before constructing the denominator, since its remaining
        // factors are relatively prime to the new numerator.
        let h = gcd(n.unsigned_abs(), g as u128) as i128;
        Self::new(n / h, mul(self.denominator / g, other.denominator / h)?)
    }

    fn mul(self, other: Self) -> Check<Self> {
        let g = gcd(self.numerator.unsigned_abs(), other.denominator as u128) as i128;
        let h = gcd(other.numerator.unsigned_abs(), self.denominator as u128) as i128;
        Self::new(
            mul(self.numerator / g, other.numerator / h)?,
            mul(self.denominator / h, other.denominator / g)?,
        )
    }

    fn mul_count(self, copies: u128) -> Check<Self> {
        if self == Self::ZERO {
            return Ok(Self::ZERO);
        }
        let g = gcd(copies, self.denominator as u128);
        let reduced = copies / g;
        let magnitude = self
            .numerator
            .unsigned_abs()
            .checked_mul(reduced)
            .ok_or(AnchoredCertificateError::RationalOverflow)?;
        let n = if self.numerator < 0 && magnitude == 1u128 << 127 {
            i128::MIN
        } else {
            let signed = i128::try_from(magnitude)
                .map_err(|_| AnchoredCertificateError::RationalOverflow)?;
            if self.numerator < 0 { -signed } else { signed }
        };
        Self::new(n, self.denominator / g as i128)
    }

    fn less(self, other: Self) -> Check<bool> {
        Ok(mul(self.numerator, other.denominator)? < mul(other.numerator, self.denominator)?)
    }

    fn is_probability(self) -> bool {
        (0..=self.denominator).contains(&self.numerator)
    }
}

impl fmt::Display for CertificateRational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.denominator == 1 {
            write!(f, "{}", self.numerator)
        } else {
            write!(f, "{}/{}", self.numerator, self.denominator)
        }
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn mul(a: i128, b: i128) -> Check<i128> {
    a.checked_mul(b)
        .ok_or(AnchoredCertificateError::RationalOverflow)
}

type Q = CertificateRational;
type Check<T> = Result<T, AnchoredCertificateError>;
const ZERO_VECTOR: [Q; 2] = [Q::ZERO; 2];

/// A fixed coordinate of a root site, supplied exactly rather than via f64.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RationalAnchor {
    /// Label in the root placement.
    pub site: SiteId,
    /// Planar [x, y] coordinates for this lower-bound query.
    pub point: [CertificateRational; 2],
}

/// One arc of a rational half-circle partition.
///
/// The start is the previous arc's end, initially (1, 0). All ends
/// must have unit norm, nonnegative y, and strictly descending x; the
/// final end must be (−1, 0). Tags name the two sites receiving opposite
/// forces. They can coincide to select zero width on this arc.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CertificateArc {
    /// The arc's ending [cos θ, sin θ].
    pub end: [CertificateRational; 2],
    /// Local site receiving the positive contribution.
    pub positive: SiteId,
    /// Local site receiving the negative contribution.
    pub negative: SiteId,
}

/// One grouped probability and claimed log lower bound for a counted term.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CertificateGroup {
    /// Nonnegative probability; all groups at a block sum must sum to one.
    pub probability: CertificateRational,
    /// Lower bound on log₂(copies/probability). Must be zero if probability is zero.
    pub log2_lower: CertificateRational,
}

/// A local certificate, explicitly bound to a node in the reachable plan.
#[derive(Clone, Debug)]
pub enum AnchoredNodeWitness {
    /// A unit, lift, product or power; no local coefficient or force.
    Deterministic(NodeId),
    /// A diagonal with a bound on log₂(cardinality).
    Diagonal {
        /// Scoped node ID.
        node: NodeId,
        /// Nonnegative log₂(cardinality) lower bound.
        log2_lower: CertificateRational,
        /// Empty selects zero force; otherwise a complete arc partition.
        arcs: Vec<CertificateArc>,
    },
    /// A full-block sum with one group per listed term (not per copy).
    BlockSum {
        /// Scoped node ID.
        node: NodeId,
        /// In the arena's listed term order.
        groups: Vec<CertificateGroup>,
        /// Empty selects zero force; otherwise a complete arc partition.
        arcs: Vec<CertificateArc>,
    },
}

/// One component of a convex combination of complete force witnesses.
///
/// Free-site balance is required for the combined force, not each component.
#[derive(Clone, Debug)]
pub struct AnchoredWitnessComponent {
    /// Nonnegative mixture weight. Component weights sum to one.
    pub weight: CertificateRational,
    /// Exactly one entry per reachable node, in [super::ExpressionPlan::node_ids]
    /// order, including deterministic nodes.
    pub nodes: Vec<AnchoredNodeWitness>,
}

/// Graph, arithmetic, and witness budgets for one checked lower bound.
///
/// Input slices and their allocations already belong to the caller. Limits
/// here charge checked graph construction and the verifier's own work; they
/// are not wall-clock or exact allocator limits.
#[derive(Clone, Copy, Debug)]
pub struct AnchoredCertificateLimits {
    /// Maximum reachable graph size.
    pub plan: ExpressionLimits,
    /// Shared work limit and cap on limbs in integer log comparisons.
    pub exact: InvariantLimits,
    /// Maximum sites in the root placement and in the verifier's scratch vectors.
    pub max_sites: usize,
    /// Maximum mixture length, including zero-weight components.
    pub max_components: usize,
    /// Maximum numerator or denominator of a nonzero log proof exponent.
    pub max_log_exponent: u32,
}

impl Default for AnchoredCertificateLimits {
    fn default() -> Self {
        Self {
            plan: ExpressionLimits {
                max_roots: 1,
                max_nodes: 4096,
                max_edges: 16384,
            },
            exact: InvariantLimits::default(),
            max_sites: 256,
            max_components: 64,
            max_log_exponent: 256,
        }
    }
}

/// A rigorously rejected certificate; no partial bound is returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum AnchoredCertificateError {
    /// Error from the checked arena or its bounded expression plan.
    Circuit(CircuitError),
    /// Exact integer work or limb limit exceeded.
    Exact(InvariantError),
    /// A fraction's requested denominator was not positive.
    InvalidDenominator,
    /// Fixed-width rational intermediate was not representable.
    RationalOverflow,
    /// A verifier scratch allocation could not be reserved.
    ScratchAllocation,
    /// The root placement exceeded its limit.
    SiteLimit,
    /// Too many mixture components.
    ComponentLimit,
    /// Integer log-comparison exponents are beyond the configured cap.
    LogExponentLimit,
    /// Empty mixture, negative weights, or weights not summing to one.
    MixtureWeights,
    /// A node entry is missing, out of order, from another arena, or the wrong kind.
    NodeWitness,
    /// A block group is missing or its probabilities/log-of-zero convention failed.
    BlockPolicy(NodeId),
    /// A requested logarithm lower bound was negative or mathematically false.
    LogBound(NodeId),
    /// A force arc references an out-of-support label or is not a valid partition.
    ArcPartition(NodeId),
    /// An anchor is foreign, absent from the root, repeated, or coincident with another.
    Anchors,
    /// Combined force is nonzero at an unanchored root site.
    Unbalanced(SiteId),
}

impl fmt::Display for AnchoredCertificateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Circuit(e) => write!(f, "invalid expression plan: {e}"),
            Self::Exact(e) => write!(f, "exact certificate arithmetic: {e}"),
            Self::InvalidDenominator => f.write_str("certificate denominator must be positive"),
            Self::RationalOverflow => f.write_str("certificate rational arithmetic overflowed"),
            Self::ScratchAllocation => f.write_str("cannot reserve certificate scratch memory"),
            Self::SiteLimit => f.write_str("certificate site limit exceeded"),
            Self::ComponentLimit => f.write_str("certificate mixture component limit exceeded"),
            Self::LogExponentLimit => f.write_str("certificate log-proof exponent limit exceeded"),
            Self::MixtureWeights => f.write_str("invalid convex mixture weights"),
            Self::NodeWitness => {
                f.write_str("certificate entries do not match the expression plan")
            }
            Self::BlockPolicy(id) => write!(f, "invalid block policy at node {}", id.index()),
            Self::LogBound(id) => write!(f, "invalid logarithm bound at node {}", id.index()),
            Self::ArcPartition(id) => {
                write!(f, "invalid force arc partition at node {}", id.index())
            }
            Self::Anchors => f.write_str("invalid or coincident root anchors"),
            Self::Unbalanced(site) => write!(f, "unbalanced force at free site {}", site.index()),
        }
    }
}

impl std::error::Error for AnchoredCertificateError {}

impl From<CircuitError> for AnchoredCertificateError {
    fn from(value: CircuitError) -> Self {
        Self::Circuit(value)
    }
}

impl From<InvariantError> for AnchoredCertificateError {
    fn from(value: InvariantError) -> Self {
        Self::Exact(value)
    }
}

fn scratch<T: Clone>(size: usize, value: T) -> Check<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(size)
        .map_err(|_| AnchoredCertificateError::ScratchAllocation)?;
    buffer.resize(size, value);
    Ok(buffer)
}

fn valid_log(
    node: NodeId,
    multiplicity: u128,
    probability: Q,
    lower: Q,
    cap: u32,
    work: &mut Work,
) -> Check<()> {
    if lower.numerator < 0 {
        return Err(AnchoredCertificateError::LogBound(node));
    }
    // Callers establish 0 < probability <= 1 and positive multiplicity.
    if lower == Q::ZERO {
        return Ok(());
    }
    let s = lower.numerator as u128;
    let t = lower.denominator as u128;
    if s.max(t) > u128::from(cap) {
        return Err(AnchoredCertificateError::LogExponentLimit);
    }
    let a = work.number(multiplicity)?;
    let b = work.number(probability.denominator as u128)?;
    let n = work.mul(&a, &b)?;
    let d = work.number(probability.numerator as u128)?;
    let two = work.number(2)?;
    let left = work.pow(&n, t)?;
    let right_base = work.pow(&d, t)?;
    let scale = work.pow(&two, s)?;
    let right = work.mul(&right_base, &scale)?;
    work.charge(left.limbs_le().len().max(right.limbs_le().len()))?;
    if left < right {
        return Err(AnchoredCertificateError::LogBound(node));
    }
    Ok(())
}

struct ForceScratch<'a> {
    root_sites: &'a [SiteId],
    total: &'a mut [[Q; 2]],
    work: &'a mut Work,
}

impl ForceScratch<'_> {
    fn apply_arcs(
        &mut self,
        node: NodeId,
        support: &[SiteId],
        arcs: &[CertificateArc],
        scale: Q,
    ) -> Check<()> {
        self.work.charge(arcs.len())?;
        if arcs.is_empty() {
            return Ok(());
        }
        let mut start = [Q::ONE, Q::ZERO];
        let half = Q::new(1, 2)?;
        for arc in arcs {
            let [x, y] = arc.end;
            if y.numerator < 0 || !x.less(start[0])? || x.mul(x)?.add(y.mul(y)?)? != Q::ONE {
                return Err(AnchoredCertificateError::ArcPartition(node));
            }
            if support.binary_search(&arc.positive).is_err()
                || support.binary_search(&arc.negative).is_err()
            {
                return Err(AnchoredCertificateError::ArcPartition(node));
            }
            if arc.positive != arc.negative && scale != Q::ZERO {
                let p = self
                    .root_sites
                    .binary_search(&arc.positive)
                    .map_err(|_| AnchoredCertificateError::ArcPartition(node))?;
                let n = self
                    .root_sites
                    .binary_search(&arc.negative)
                    .map_err(|_| AnchoredCertificateError::ArcPartition(node))?;
                let f = [
                    y.sub(start[1])?.mul(half)?.mul(scale)?,
                    start[0].sub(x)?.mul(half)?.mul(scale)?,
                ];
                for (j, v) in f.into_iter().enumerate() {
                    self.total[p][j] = self.total[p][j].add(v)?;
                    self.total[n][j] = self.total[n][j].sub(v)?;
                }
            }
            start = arc.end;
        }
        if start != [Q::integer(-1), Q::ZERO] {
            return Err(AnchoredCertificateError::ArcPartition(node));
        }
        Ok(())
    }
}

/// Verify and return an exact lower bound on the anchored spectral infimum.
///
/// The checked arena supplies the labels and expression topology only. Its
/// stored binary64 coordinates are **not** constraints in this query: only
/// the supplied rational anchors are fixed. Every other root label can move
/// anywhere in the plane. Anchors must have distinct labels and coordinates.
/// The bound holds on the continuous scalar extension and, by restriction,
/// on its distinct-coordinate domain. This is not a primal candidate, a
/// claim of attainment, or a method to find certificates.
///
/// Arcs use the planar half-perimeter width integral; grouped logarithm
/// inequalities are checked with bounded exact integers. Work and overflow
/// are separate errors, and no floating-point estimate substitutes for either.
///
/// # Errors
/// Rejects invalid plans, anchors, policies, forces, exact log inequalities,
/// and work or arithmetic exhaustion. No partial result is returned.
pub fn verify_anchored_lower_bound(
    arena: &Arena,
    root: NodeId,
    anchors: &[RationalAnchor],
    components: &[AnchoredWitnessComponent],
    limits: AnchoredCertificateLimits,
) -> Check<CertificateRational> {
    if components.len() > limits.max_components {
        return Err(AnchoredCertificateError::ComponentLimit);
    }
    if components.is_empty() {
        return Err(AnchoredCertificateError::MixtureWeights);
    }
    let sites = arena.placement_sites(arena.node(root)?.placement)?;
    if sites.len() > limits.max_sites {
        return Err(AnchoredCertificateError::SiteLimit);
    }
    if anchors.len() > sites.len() {
        return Err(AnchoredCertificateError::Anchors);
    }
    let plan = arena.plan_with_limits(&[root], limits.plan)?;
    let ids = plan.node_ids();
    let mut work = Work::new(limits.exact);
    work.charge(sites.len())?;
    work.charge(ids.len())?;
    work.charge(components.len())?;
    let mut anchored = scratch(sites.len(), None)?;
    for (i, anchor) in anchors.iter().enumerate() {
        work.charge(i + 1)?;
        let at = sites
            .binary_search(&anchor.site)
            .map_err(|_| AnchoredCertificateError::Anchors)?;
        if anchored[at].is_some() || anchors[..i].iter().any(|a| a.point == anchor.point) {
            return Err(AnchoredCertificateError::Anchors);
        }
        anchored[at] = Some(anchor.point);
    }
    let mut total = scratch(sites.len(), ZERO_VECTOR)?;
    let mut reach = scratch(ids.len(), Q::ZERO)?;
    let mut weights = Q::ZERO;
    let mut force = ForceScratch {
        root_sites: sites,
        total: &mut total,
        work: &mut work,
    };
    for component in components {
        if !component.weight.is_probability() {
            return Err(AnchoredCertificateError::MixtureWeights);
        }
        weights = weights.add(component.weight)?;
        if component.nodes.len() != ids.len() {
            return Err(AnchoredCertificateError::NodeWitness);
        }
        force.work.charge(ids.len())?;
        reach.fill(Q::ZERO);
        let root_slot = plan
            .slot(root)
            .ok_or(AnchoredCertificateError::NodeWitness)?;
        reach[root_slot] = component.weight;
        // The reach is already multiplied by the mixture weight; linearity
        // makes this equivalent to summing weighted component forces at the end.
        for (i, (&id, witness)) in ids.iter().zip(&component.nodes).enumerate().rev() {
            let view = arena.node(id)?;
            let lambda = reach[i];
            let mut add_child = |child, amount| -> Check<()> {
                let slot = plan
                    .slot(child)
                    .ok_or(AnchoredCertificateError::NodeWitness)?;
                reach[slot] = reach[slot].add(amount)?;
                Ok(())
            };
            match (view.op, witness) {
                (Op::Unit, AnchoredNodeWitness::Deterministic(node)) if *node == id => {}
                (Op::Lift { child }, AnchoredNodeWitness::Deterministic(node)) if *node == id => {
                    force.work.charge(1)?;
                    add_child(*child, lambda)?;
                }
                (Op::Power { child, copies }, AnchoredNodeWitness::Deterministic(node))
                    if *node == id =>
                {
                    force.work.charge(1)?;
                    add_child(*child, lambda.mul_count(copies.get())?)?;
                }
                (Op::Product { children }, AnchoredNodeWitness::Deterministic(node))
                    if *node == id =>
                {
                    force.work.charge(children.len())?;
                    for &child in children {
                        add_child(child, lambda)?;
                    }
                }
                (
                    Op::Diagonal { cardinality },
                    AnchoredNodeWitness::Diagonal {
                        node,
                        log2_lower,
                        arcs,
                    },
                ) if *node == id => {
                    valid_log(
                        id,
                        u128::from(cardinality.get()),
                        Q::ONE,
                        *log2_lower,
                        limits.max_log_exponent,
                        force.work,
                    )?;
                    let support = arena.placement_sites(view.placement)?;
                    force.apply_arcs(id, support, arcs, lambda.mul(*log2_lower)?)?;
                }
                (Op::BlockSum { terms }, AnchoredNodeWitness::BlockSum { node, groups, arcs })
                    if *node == id =>
                {
                    if groups.len() != terms.len() {
                        return Err(AnchoredCertificateError::BlockPolicy(id));
                    }
                    force.work.charge(terms.len())?;
                    let mut sum = Q::ZERO;
                    let mut coefficient = Q::ZERO;
                    for (term, group) in terms.iter().zip(groups) {
                        let q = group.probability;
                        if !q.is_probability() || (q == Q::ZERO && group.log2_lower != Q::ZERO) {
                            return Err(AnchoredCertificateError::BlockPolicy(id));
                        }
                        sum = sum.add(q)?;
                        if q != Q::ZERO {
                            valid_log(
                                id,
                                term.copies.get(),
                                q,
                                group.log2_lower,
                                limits.max_log_exponent,
                                force.work,
                            )?;
                            let mass = lambda.mul(q)?;
                            add_child(term.child, mass)?;
                            coefficient = coefficient.add(mass.mul(group.log2_lower)?)?;
                        }
                    }
                    if sum != Q::ONE {
                        return Err(AnchoredCertificateError::BlockPolicy(id));
                    }
                    let support = arena.placement_sites(view.placement)?;
                    force.apply_arcs(id, support, arcs, coefficient)?;
                }
                _ => return Err(AnchoredCertificateError::NodeWitness),
            }
        }
    }
    if weights != Q::ONE {
        return Err(AnchoredCertificateError::MixtureWeights);
    }
    let mut value = Q::ZERO;
    for ((&site, position), force) in sites.iter().zip(anchored).zip(total) {
        if let Some([x, y]) = position {
            value = value.add(force[0].mul(x)?)?.add(force[1].mul(y)?)?;
        } else if force != ZERO_VECTOR {
            return Err(AnchoredCertificateError::Unbalanced(site));
        }
    }
    Ok(value)
}

mod replay;
pub use replay::{
    MultiSiteSearchError, MultiSiteSearchOptions, MultiSiteSearchResult, MultiSiteSearchStop,
    PlacementDomain, PlacementReplayError, RationalFreeSite, SingleSiteSearchError,
    SingleSiteSearchOptions, SingleSiteSearchResult, SingleSiteSearchStop, VerifiedPlacementGap,
    search_anchored_multi_site_gap, search_anchored_single_site_gap, verify_anchored_placement_gap,
};

pub(super) mod automatic_wire;
