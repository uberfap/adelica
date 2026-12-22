use std::fmt;
use std::num::NonZeroU128;

use crate::Point;
use crate::certified_costs::{Enclosure, EnclosureError, distance, log2_integer};
use crate::planar_cuts::{
    PlanarCutBudget, PlanarCutError, PlanarCutSeparation, planar_cut_measure, planar_cuts,
};

use super::exact::{Work, cut_profile, ranks_proportional};
use super::{
    Arena, CircuitError, ExactInvariant, ExpressionLimits, InvariantError, InvariantLimits, NodeId,
    Op, RankProfileMismatch, SpectralGapEquality,
};

/// Graph and shared exact-integer budgets for one small cut-gap certificate.
#[derive(Clone, Copy, Debug)]
pub struct CertifiedGapLimits {
    /// Plan limits for the reachable expression DAG.
    pub plan: ExpressionLimits,
    /// Shared limb and work limits for all exact ranks and comparisons.
    pub exact: InvariantLimits,
}

impl Default for CertifiedGapLimits {
    fn default() -> Self {
        Self {
            plan: ExpressionLimits {
                max_roots: 1,
                max_nodes: 16_384,
                max_edges: 65_536,
            },
            exact: InvariantLimits::default(),
        }
    }
}

/// Structural failure or exact-resource overrun, distinct from a missing
/// numerical enclosure in a successful result.
#[derive(Debug)]
pub enum CertifiedGapError {
    /// This narrow implementation accepts at most three input sites.
    TooManySites,
    /// The root must be a full-block sum with exactly two counted terms.
    NotTwoTermBlockSum,
    /// Both children must be composed without any further block sums.
    NestedBlockSum(NodeId),
    /// Invalid expression or exceeded plan limits.
    Circuit(CircuitError),
    /// Could not obtain the exact planar cut support.
    Geometry(PlanarCutError),
    /// An exact integer query or comparison exceeded its limits.
    Exact(InvariantError),
}

impl fmt::Display for CertifiedGapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManySites => {
                f.write_str("certified cut gaps currently support at most three sites")
            }
            Self::NotTwoTermBlockSum => {
                f.write_str("the root must be a full-block sum of two counted terms")
            }
            Self::NestedBlockSum(id) => write!(
                f,
                "nested block sum {} is outside the certificate scope",
                id.index()
            ),
            Self::Circuit(e) => write!(f, "invalid expression plan: {e}"),
            Self::Geometry(e) => write!(f, "cannot obtain exact planar cut support: {e}"),
            Self::Exact(e) => write!(f, "cannot compute or compare exact cut ranks: {e}"),
        }
    }
}

impl std::error::Error for CertifiedGapError {}

impl From<CircuitError> for CertifiedGapError {
    fn from(value: CircuitError) -> Self {
        Self::Circuit(value)
    }
}

impl From<InvariantError> for CertifiedGapError {
    fn from(value: InvariantError) -> Self {
        Self::Exact(value)
    }
}

/// Exact support and, when available, a finite enclosure of one cut mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedSmallCutMass {
    /// Exact for the supplied stored coordinates, independent of the enclosure.
    pub separation: PlanarCutSeparation,
    /// A finite binary64 enclosure, or a separately typed numerical failure.
    /// A strict cut may have a zero lower endpoint.
    pub mass: Result<Enclosure, EnclosureError>,
}

/// Obtain exact support and enclose a prescribed cut mass on two or three
/// input sites. Coincident sites are allowed and never strictly separated.
/// For a zero-mass cut this returns the exact interval `[0,0]`.
///
/// # Errors
/// A malformed partition or a placement beyond the supported size is a
/// structural error. A non-finite intermediate enclosure is reported in
/// the result's mass field and does not invalidate its exact support.
pub fn certified_small_cut_mass(
    sites: &[Point],
    side: &[bool],
) -> Result<CertifiedSmallCutMass, CertifiedGapError> {
    if sites.len() > 3 {
        return Err(CertifiedGapError::TooManySites);
    }
    let separation = planar_cut_measure(sites, side, 2)
        .map_err(CertifiedGapError::Geometry)?
        .separation;
    let mass = if separation == PlanarCutSeparation::Strict {
        SmallGeometry::new(sites).positive_mass(side)
    } else {
        Ok(Enclosure::thin(0.))
    };
    Ok(CertifiedSmallCutMass { separation, mass })
}

/// An exact positive-support cut of the root and its numerical enclosures.
#[derive(Clone, Debug)]
pub struct CertifiedGapCut {
    /// Mask in canonical root site order, site zero false.
    pub side: Vec<bool>,
    /// Unweighted exact ranks of the two children in term order.
    pub child_ranks: [ExactInvariant; 2],
    /// Counted exact root rank, the sum of the two weighted child ranks.
    pub root_rank: ExactInvariant,
    /// Rigorous cut mass, if a finite interval can be returned.
    pub mass: Result<Enclosure, EnclosureError>,
    /// Cut mass times the binary logarithm of the exact root rank.
    pub integrated_log_rank: Result<Enclosure, EnclosureError>,
}

/// Rigorous enclosures and an independent exact equality or mismatch witness.
///
/// Scope: at most three sites, exactly two root block terms, no nested
/// block sums. These intervals are for the real-valued mathematical objects,
/// not an error bar inferred from the existing estimator.
#[derive(Clone, Debug)]
pub struct CertifiedTwoTermGap {
    /// Exact copy count of each child in term order.
    pub copies: [NonZeroU128; 2],
    /// Every positive-support cut in lexicographic canonical mask order.
    pub cuts: Vec<CertifiedGapCut>,
    /// Exact equality or strictness; a missing numeric interval does not
    /// weaken this structural result.
    pub equality: SpectralGapEquality,
    /// Integral of the binary log of the exact root cut ranks.
    pub integrated_cut_cost: Result<Enclosure, EnclosureError>,
    /// Spectral cost, obtained from the integrated interval and gap as
    /// a nonnegative difference.
    pub spectral_cost: Result<Enclosure, EnclosureError>,
    /// True integrated rank minus spectral cost. A zero lower endpoint
    /// alone never certifies equality.
    pub gap: Result<Enclosure, EnclosureError>,
}

/// Certify a two-term root gap on at most three sites. The subexpressions
/// may use units, shared-index diagonals, lifts, independent products
/// and powers, but no nested block sums. Copy counts are not expanded.
///
/// # Errors
/// A structural or exact-work-budget error returns no partial result.
/// A failed numerical enclosure instead remains in its respective field,
/// retaining all exact positive-support cuts, ranks and equality evidence.
pub fn certified_two_term_gap(
    arena: &Arena,
    root: NodeId,
    limits: CertifiedGapLimits,
) -> Result<CertifiedTwoTermGap, CertifiedGapError> {
    let view = arena.node(root)?;
    let sites = arena.placement_sites(view.placement)?;
    if sites.len() > 3 {
        return Err(CertifiedGapError::TooManySites);
    }
    let Op::BlockSum { terms } = view.op else {
        return Err(CertifiedGapError::NotTwoTermBlockSum);
    };
    let [first, second] = terms.as_slice() else {
        return Err(CertifiedGapError::NotTwoTermBlockSum);
    };
    let plan = arena.plan_with_limits(&[root], limits.plan)?;
    for &node in plan.node_ids() {
        if node != root && matches!(arena.node(node)?.op, Op::BlockSum { .. }) {
            return Err(CertifiedGapError::NestedBlockSum(node));
        }
    }

    let points: Vec<_> = sites
        .iter()
        .map(|site| arena.points()[site.index()])
        .collect();
    let cuts = planar_cuts(
        &points,
        PlanarCutBudget {
            max_pairs: 3,
            max_mask_entries: 9,
        },
    )
    .map_err(CertifiedGapError::Geometry)?;
    let geometry = SmallGeometry::new(&points);
    let root_slot = plan.slot(root).expect("planned root");
    let child_slots = [
        plan.slot(first.child).expect("planned child"),
        plan.slot(second.child).expect("planned child"),
    ];
    let copies = [first.copies, second.copies];
    let mut work = Work::new(limits.exact);
    let mut rows = Vec::with_capacity(cuts.len());

    for cut in cuts {
        let profile = cut_profile(&plan, sites, &cut.side, &mut work)?;
        work.charge(profile.ranks[root_slot].limbs_le().len())?;
        for slot in child_slots {
            work.charge(profile.ranks[slot].limbs_le().len())?;
        }
        let root_rank = profile.ranks[root_slot].clone();
        let child_ranks = child_slots.map(|slot| profile.ranks[slot].clone());
        let mass = geometry.positive_mass(&cut.side);
        let integrated_log_rank = mass.and_then(|m| m.checked_mul(rank_log(&root_rank)?));
        rows.push(CertifiedGapCut {
            side: cut.side,
            child_ranks,
            root_rank,
            mass,
            integrated_log_rank,
        });
    }

    let mut proportional = [[true; 3]; 3];
    let mut equality = SpectralGapEquality::Equal;
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows.iter().enumerate().skip(i + 1) {
            let same = ranks_proportional(
                &mut work,
                &a.child_ranks[0],
                &a.child_ranks[1],
                &b.child_ranks[0],
                &b.child_ranks[1],
            )?;
            proportional[i][j] = same;
            if !same && equality == SpectralGapEquality::Equal {
                equality = SpectralGapEquality::Strict(RankProfileMismatch {
                    node: root,
                    reference_cut: i,
                    other_cut: j,
                    anchor_term: 0,
                    other_term: 1,
                });
            }
        }
    }

    let integrated_cut_cost = rows.iter().try_fold(Enclosure::thin(0.), |total, row| {
        total.checked_add(row.integrated_log_rank?)
    });
    let gap = if equality == SpectralGapEquality::Equal {
        Ok(Enclosure::thin(0.))
    } else {
        geometry
            .total_mass()
            .and_then(|total| enclose_gap(&rows, copies, proportional, total))
            .map_err(intermediate_error)
    };
    let spectral_cost = integrated_cut_cost
        .and_then(|integrated| Ok(integrated.nonnegative_difference(gap?)))
        .map_err(intermediate_error);

    Ok(CertifiedTwoTermGap {
        copies,
        cuts: rows,
        equality,
        integrated_cut_cost,
        spectral_cost,
        gap,
    })
}

struct SmallGeometry {
    // AB, AC, BC. An unused edge of a one- or two-site placement is zero.
    sides: [Result<Enclosure, EnclosureError>; 3],
    count: usize,
}

impl SmallGeometry {
    fn new(points: &[Point]) -> Self {
        let sides = [(0, 1), (0, 2), (1, 2)].map(|(i, j)| {
            if j < points.len() {
                distance(points[i], points[j])
            } else {
                Ok(Enclosure::thin(0.))
            }
        });
        Self {
            sides,
            count: points.len(),
        }
    }

    fn half_side(&self, i: usize) -> Result<Enclosure, EnclosureError> {
        self.sides[i]?.checked_mul(Enclosure::thin(0.5))
    }

    fn total_mass(&self) -> Result<Enclosure, EnclosureError> {
        match self.count {
            0 | 1 => Ok(Enclosure::thin(0.)),
            2 => self.sides[0],
            3 => self
                .half_side(0)?
                .checked_add(self.half_side(1)?)?
                .checked_add(self.half_side(2)?),
            _ => unreachable!("checked size"),
        }
    }

    fn positive_mass(&self, side: &[bool]) -> Result<Enclosure, EnclosureError> {
        match side {
            [_, _] => self.sides[0],
            [a, b, c] => {
                let (ab, ac, bc) = if b == c {
                    (0, 1, 2)
                } else if a == c {
                    (0, 2, 1)
                } else {
                    (1, 2, 0)
                };
                self.triangle_mass(ab, ac, bc).map_err(intermediate_error)
            }
            _ => unreachable!("a proper small cut"),
        }
    }

    fn triangle_mass(&self, ab: usize, ac: usize, bc: usize) -> Result<Enclosure, EnclosureError> {
        Ok(self
            .half_side(ab)?
            .checked_add(self.half_side(ac)?)?
            .nonnegative_difference(self.half_side(bc)?))
    }
}

fn intermediate_error(error: EnclosureError) -> EnclosureError {
    // Overflow of a distance, total weight, variance or cut integral
    // need not prove overflow of a later difference or normalized gap.
    match error {
        EnclosureError::Unrepresentable => EnclosureError::UnresolvedUpperBound,
        other => other,
    }
}

pub(super) fn enclosed_limbs(
    mut limbs: impl Iterator<Item = u32>,
) -> Result<Enclosure, EnclosureError> {
    limbs.try_fold(Enclosure::thin(0.), |prefix, digit| {
        prefix
            .checked_mul(Enclosure::thin(4_294_967_296.))?
            .checked_add(Enclosure::thin(f64::from(digit)))
    })
}

fn counted_rank(rank: &ExactInvariant, copies: NonZeroU128) -> Result<Enclosure, EnclosureError> {
    let limbs = rank.limbs_le();
    if limbs.len() > 32 {
        // At least 2^1024, beyond binary64. Used only for a lower curvature
        // bound, which can conservatively fall back to zero in this case.
        return Err(EnclosureError::Unrepresentable);
    }
    let copies = enclosed_limbs((0..4).rev().map(|i| (copies.get() >> (32 * i)) as u32))?;
    enclosed_limbs(limbs.iter().rev().copied())?.checked_mul(copies)
}

fn nonzero(value: u128) -> NonZeroU128 {
    NonZeroU128::new(value).expect("nonzero expression rank")
}

pub(super) fn rank_log(rank: &ExactInvariant) -> Result<Enclosure, EnclosureError> {
    if let Some(value) = rank.checked_value() {
        return Ok(log2_integer(nonzero(value)));
    }
    let limbs = rank.limbs_le();
    let offset = limbs.len() - 3;
    let top = limbs[offset..]
        .iter()
        .rev()
        .fold(0_u128, |n, &limb| (n << 32) | u128::from(limb));
    // The true rank is within [top, top+1] times 2^(32*offset).
    // No binary64 logarithm or conversion of the whole rank is required.
    let logs = Enclosure::from_bounds(
        log2_integer(nonzero(top)).lower(),
        log2_integer(nonzero(top + 1)).upper(),
    )?;
    let shift = 32 * (offset as u128);
    logs.checked_add(enclosed_limbs(
        (0..4).rev().map(|i| (shift >> (32 * i)) as u32),
    )?)
}

fn row_curvature(
    row: &CertifiedGapCut,
    copies: [NonZeroU128; 2],
) -> Result<(Enclosure, bool, bool), EnclosureError> {
    let a = counted_rank(&row.child_ranks[0], copies[0])?;
    let b = counted_rank(&row.child_ranks[1], copies[1])?;
    let sum = a.checked_add(b)?;
    let curvature = a.checked_div(sum)?.checked_mul(b.checked_div(sum)?)?;
    Ok((curvature, a.lower() >= b.upper(), b.lower() >= a.upper()))
}

fn curvature_hull(
    rows: &[CertifiedGapCut],
    copies: [NonZeroU128; 2],
) -> Result<Enclosure, EnclosureError> {
    let mut lower = 0.25_f64;
    let mut observed_upper = 0.0_f64;
    let mut all_at_or_above_one = true;
    let mut all_at_or_below_one = true;
    for row in rows {
        let Ok((curvature, above_one, below_one)) = row_curvature(row, copies) else {
            // Could not certify the curvature of an endpoint. This does
            // not erase exact strictness or prevent a generic bound.
            return Enclosure::from_bounds(0., 0.25);
        };
        lower = lower.min(curvature.lower());
        observed_upper = observed_upper.max(curvature.upper());
        all_at_or_above_one &= above_one;
        all_at_or_below_one &= below_one;
    }
    let upper = if all_at_or_above_one || all_at_or_below_one {
        // With all odds on one side of 1, logistic curvature is monotone
        // over their hull and its maximum is also an observed endpoint.
        observed_upper.min(0.25)
    } else {
        0.25
    };
    Enclosure::from_bounds(lower, upper)
}

fn enclose_gap(
    rows: &[CertifiedGapCut],
    copies: [NonZeroU128; 2],
    proportional: [[bool; 3]; 3],
    total: Enclosure,
) -> Result<Enclosure, EnclosureError> {
    if total.lower() == 0. {
        return Err(EnclosureError::UnresolvedDenominator);
    }
    let logs = rows
        .iter()
        .map(|row| {
            Ok([
                rank_log(&row.child_ranks[0])?,
                rank_log(&row.child_ranks[1])?,
            ])
        })
        .collect::<Result<Vec<_>, EnclosureError>>()?;
    let mut variance_times_mass = Enclosure::thin(0.);
    for (i, &a) in logs.iter().enumerate() {
        for (j, &b) in logs.iter().enumerate().skip(i + 1) {
            if proportional[i][j] {
                continue;
            }
            let left = a[0].checked_add(b[1])?;
            let right = b[0].checked_add(a[1])?;
            let contrast = left
                .nonnegative_difference(right)
                .checked_add(right.nonnegative_difference(left))?;
            let square = contrast.checked_mul(contrast)?;
            let pair_mass = rows[i]
                .mass?
                .checked_div(total)?
                .checked_mul(rows[j].mass?)?;
            variance_times_mass =
                variance_times_mass.checked_add(pair_mass.checked_mul(square)?)?;
        }
    }
    // Binary64 neighbors verified by the exact-rational atanh series
    // in tools/certified_planar_gap_oracle.py.
    let ln2 = Enclosure::from_bounds(
        f64::from_bits(0x3fe6_2e42_fefa_39ef),
        f64::from_bits(0x3fe6_2e42_fefa_39f0),
    )?;
    let curvature = curvature_hull(rows, copies)?;
    variance_times_mass
        .checked_mul(Enclosure::thin(0.5))?
        .checked_mul(ln2)?
        .checked_mul(curvature)
}
