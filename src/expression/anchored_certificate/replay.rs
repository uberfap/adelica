mod counted;
mod multi_search;
mod search;
pub use multi_search::{
    MultiSiteSearchError, MultiSiteSearchOptions, MultiSiteSearchResult, MultiSiteSearchStop,
    search_anchored_multi_site_gap,
};
pub use search::{
    SingleSiteSearchError, SingleSiteSearchOptions, SingleSiteSearchResult, SingleSiteSearchStop,
    search_anchored_single_site_gap,
};

use super::*;

/// A proposed coordinate for one free root site.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RationalFreeSite {
    /// Label in the root placement.
    pub site: SiteId,
    /// Exact planar coordinates.
    pub point: [Q; 2],
}

/// Feasibility domain for a proposed placement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlacementDomain {
    /// All root labels must occupy different points.
    Distinct,
    /// Free sites may coincide with each other or the fixed anchors.
    CollisionRelaxed,
}

/// Bounds certified for the same anchored problem.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifiedPlacementGap {
    /// Lower bound on the infimum, from the exact force witness.
    pub lower: Q,
    /// Upper bound on the proposed placement's cost.
    pub upper: Q,
    /// Maximum possible suboptimality of the proposed placement.
    pub gap_bound: Q,
}

impl VerifiedPlacementGap {
    /// Whether this placement is proved to attain the infimum.
    #[must_use]
    pub fn proves_attainment(&self) -> bool {
        self.lower == self.upper
    }
}

/// A placement replay failure. No partial gap is returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum PlacementReplayError {
    /// Invalid or resource-limited lower-bound verification.
    Lower(AnchoredCertificateError),
    /// Malformed free-site labels, or a collision in the distinct domain.
    Infeasible,
    /// The upper evaluator does not yet support this node.
    Unsupported(NodeId),
    /// The upper evaluator could not complete within its resource limits.
    Upper(AnchoredCertificateError),
    /// The computed bounds are inconsistent.
    Inconsistent,
}

impl fmt::Display for PlacementReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lower(e) => write!(f, "lower certificate: {e}"),
            Self::Upper(e) => write!(f, "upper evaluation: {e}"),
            Self::Infeasible => f.write_str("infeasible free-site placement"),
            Self::Unsupported(id) => {
                write!(f, "upper evaluation does not support node {}", id.index())
            }
            Self::Inconsistent => f.write_str("verified lower bound exceeds computed upper bound"),
        }
    }
}

impl std::error::Error for PlacementReplayError {}

type Replay<T> = Result<T, PlacementReplayError>;
use PlacementReplayError as Error;

fn sqrt_upper(s: Q) -> Check<Q> {
    let n = s.numerator as u128;
    let d = s.denominator as u128;
    let (a, b) = (n.isqrt(), d.isqrt());
    if a * a == n && b * b == d {
        return Q::new(a as i128, b as i128);
    }
    // floor(s * 2^(2k)) has the same floor square root as s * 2^(2k).
    // For non-square rationals the next grid point is strictly above the root.
    let k = ((n.leading_zeros() / 2).min(24)) as usize;
    let scaled = (n << (2 * k)) / d;
    Q::new((scaled.isqrt() + 1) as i128, 1i128 << k)
}

fn log2_upper(d: u32, work: &mut Work) -> Check<Q> {
    if d.is_power_of_two() {
        return Ok(Q::integer(i128::from(d.trailing_zeros())));
    }
    // For non-powers of two, d^32 is not a power of two: its bit length
    // is ceil(32 log2(d)), which gives an exact outward rounding.
    let integer = work.number(u128::from(d))?;
    let power = work.pow(&integer, 32)?;
    let limbs = power.limbs_le();
    let last = limbs[limbs.len() - 1];
    Q::new(
        (32 * limbs.len() - last.leading_zeros() as usize) as i128,
        32,
    )
}

fn turn(a: [Q; 2], b: [Q; 2], c: [Q; 2]) -> Check<i128> {
    let p = b[0].sub(a[0])?.mul(c[1].sub(a[1])?)?;
    let q = b[1].sub(a[1])?.mul(c[0].sub(a[0])?)?;
    Ok(p.sub(q)?.numerator)
}

fn chord(a: [Q; 2], b: [Q; 2]) -> Check<Q> {
    let x = a[0].sub(b[0])?;
    let y = a[1].sub(b[1])?;
    sqrt_upper(x.mul(x)?.add(y.mul(y)?)?)
}

fn chain_length(
    points: impl Iterator<Item = [Q; 2]>,
    hull: &mut Vec<[Q; 2]>,
    work: &mut Work,
) -> Check<Q> {
    hull.clear();
    for p in points {
        work.charge(1)?;
        while hull.len() >= 2 {
            work.charge(1)?;
            let n = hull.len();
            if turn(hull[n - 2], hull[n - 1], p)? > 0 {
                break;
            }
            hull.pop();
        }
        hull.push(p);
    }
    let mut length = Q::ZERO;
    for pair in hull.windows(2) {
        work.charge(1)?;
        length = length.add(chord(pair[0], pair[1])?)?;
    }
    Ok(length)
}

fn half_perimeter(
    support: &[SiteId],
    sites: &[SiteId],
    coordinates: &[Option<[Q; 2]>],
    work: &mut Work,
) -> Check<Q> {
    let mut points = scratch(support.len(), ZERO_VECTOR)?;
    for (p, label) in points.iter_mut().zip(support) {
        work.charge(1)?;
        let at = sites
            .binary_search(label)
            .map_err(|_| InvariantError::PlacementMismatch)?;
        *p = coordinates[at].ok_or(InvariantError::PlacementMismatch)?;
    }
    // Fallible insertion sort: at most max_sites points and each comparison
    // is work-charged, including the first comparison of each insertion.
    for i in 1..points.len() {
        for j in (1..=i).rev() {
            work.charge(1)?;
            let (a, b) = (points[j], points[j - 1]);
            if a[0].less(b[0])? || (a[0] == b[0] && a[1].less(b[1])?) {
                points.swap(j, j - 1);
            } else {
                break;
            }
        }
    }
    points.dedup();
    if points.len() <= 1 {
        return Ok(Q::ZERO);
    }
    let mut hull = scratch(points.len(), ZERO_VECTOR)?;
    let a = chain_length(points.iter().copied(), &mut hull, work)?;
    let b = chain_length(points.iter().rev().copied(), &mut hull, work)?;
    a.add(b)?.mul(Q::new(1, 2)?)
}

fn evaluate_upper(
    arena: &Arena,
    root: NodeId,
    anchors: &[RationalAnchor],
    free_sites: &[RationalFreeSite],
    domain: PlacementDomain,
    limits: AnchoredCertificateLimits,
) -> Replay<Q> {
    let map_circuit = |e| Error::Upper(AnchoredCertificateError::Circuit(e));
    let sites = arena
        .placement_sites(arena.node(root).map_err(map_circuit)?.placement)
        .map_err(map_circuit)?;
    if sites.len() > limits.max_sites {
        return Err(Error::Upper(AnchoredCertificateError::SiteLimit));
    }
    if sites.len().checked_sub(anchors.len()) != Some(free_sites.len()) {
        return Err(Error::Infeasible);
    }
    let mut work = Work::new(limits.exact);
    let mut points = scratch(sites.len(), None).map_err(Error::Upper)?;
    for (label, point) in anchors
        .iter()
        .map(|a| (a.site, a.point))
        .chain(free_sites.iter().map(|s| (s.site, s.point)))
    {
        work.charge(1)
            .map_err(AnchoredCertificateError::from)
            .map_err(Error::Upper)?;
        let at = sites.binary_search(&label).map_err(|_| Error::Infeasible)?;
        if points[at].is_some() {
            return Err(Error::Infeasible);
        }
        if domain == PlacementDomain::Distinct {
            work.charge(points.len())
                .map_err(AnchoredCertificateError::from)
                .map_err(Error::Upper)?;
            if points.contains(&Some(point)) {
                return Err(Error::Infeasible);
            }
        }
        points[at] = Some(point);
    }
    let plan = arena
        .plan_with_limits(&[root], limits.plan)
        .map_err(map_circuit)?;
    let mut upper = scratch(plan.node_ids().len(), Q::ZERO).map_err(Error::Upper)?;
    let mut seen_block = false;
    for (i, &id) in plan.node_ids().iter().enumerate() {
        let view = arena.node(id).map_err(map_circuit)?;
        let child_value = |child| {
            plan.slot(child).filter(|&j| j < i).map(|j| upper[j]).ok_or(
                AnchoredCertificateError::Exact(InvariantError::PlacementMismatch),
            )
        };
        if matches!(view.op, Op::BlockSum { .. }) {
            if seen_block {
                return Err(Error::Unsupported(id));
            }
            seen_block = true;
        }
        upper[i] = (|| -> Check<Q> {
            work.charge(1)?;
            match view.op {
                Op::Unit => Ok(Q::ZERO),
                Op::Lift { child } => child_value(*child),
                Op::Product { children } => {
                    work.charge(children.len())?;
                    children
                        .iter()
                        .try_fold(Q::ZERO, |sum, &child| sum.add(child_value(child)?))
                }
                Op::Power { child, copies } => child_value(*child)?.mul_count(copies.get()),
                Op::Diagonal { cardinality } => {
                    if cardinality.get() == 1 {
                        return Ok(Q::ZERO);
                    }
                    let support = arena.placement_sites(view.placement)?;
                    let h = half_perimeter(support, sites, &points, &mut work)?;
                    if h == Q::ZERO {
                        return Ok(h);
                    }
                    h.mul(log2_upper(cardinality.get(), &mut work)?)
                }
                Op::BlockSum { terms } => {
                    work.charge(terms.len())?;
                    let support = arena.placement_sites(view.placement)?;
                    let scale = half_perimeter(support, sites, &points, &mut work)?;
                    let mut inputs = scratch(terms.len(), (Q::ZERO, 0))?;
                    for (input, term) in inputs.iter_mut().zip(terms) {
                        *input = (child_value(term.child)?, term.copies.get());
                    }
                    counted::upper(scale, &inputs, &mut work)
                }
            }
        })()
        .map_err(Error::Upper)?;
    }
    plan.slot(root)
        .map(|i| upper[i])
        .ok_or(Error::Upper(AnchoredCertificateError::Exact(
            InvariantError::PlacementMismatch,
        )))
}

/// Replay an existing lower certificate and proposed rational free-site coordinates.
///
/// Both witnesses use the same arena, root and exact anchors. Stored binary64
/// positions are ignored. The upper cost is recomputed for units, diagonals,
/// lifts, products, powers, and at most one reachable counted direct sum.
/// Each side gets its own copy of the supplied limits. All upper arithmetic
/// is exact rational or rounded upward using integer arithmetic.
///
/// # Errors
/// Returns a typed failure on an invalid lower witness, infeasible placement,
/// unsupported node, resource/arithmetic failure, or inconsistent bounds.
pub fn verify_anchored_placement_gap(
    arena: &Arena,
    root: NodeId,
    anchors: &[RationalAnchor],
    components: &[AnchoredWitnessComponent],
    free_sites: &[RationalFreeSite],
    domain: PlacementDomain,
    limits: AnchoredCertificateLimits,
) -> Replay<VerifiedPlacementGap> {
    let lower = verify_anchored_lower_bound(arena, root, anchors, components, limits)
        .map_err(Error::Lower)?;
    let upper = evaluate_upper(arena, root, anchors, free_sites, domain, limits)?;
    checked_gap(lower, upper)
}

fn checked_gap(lower: Q, upper: Q) -> Replay<VerifiedPlacementGap> {
    let gap_bound = upper.sub(lower).map_err(Error::Upper)?;
    if gap_bound.numerator() < 0 {
        return Err(Error::Inconsistent);
    }
    Ok(VerifiedPlacementGap {
        lower,
        upper,
        gap_bound,
    })
}
