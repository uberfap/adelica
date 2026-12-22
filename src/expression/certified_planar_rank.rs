//! Certified planar integration of exact structured flattening ranks.

use crate::certified_costs::{Enclosure, EnclosureError};
use crate::planar_kappa::{
    KAPPA_INTERVAL_DENOMINATOR, KappaInterval, KappaMstLimits, KappaReferenceCut,
    KappaReferenceError, MAX_KAPPA_MST_SITES, planar_kappa_mst,
};

use super::certified_gap::{enclosed_limbs, rank_log};
use super::exact::{Work, cut_profile};
use super::{
    Arena, CertifiedGapLimits, CircuitError, ExactInvariant, ExpressionLimits, InvariantError,
    InvariantLimits, NodeId, SiteId,
};
use std::fmt;

/// Independent geometric, graph and exact-integer budgets for one report.
#[derive(Clone, Copy, Debug)]
pub struct CertifiedPlanarRankLimits {
    /// Site, distinct event-cell and logical geometry limits for the exact sweep.
    pub geometry: KappaMstLimits,
    /// Reachable expression-DAG limits, planned once for the root.
    pub plan: ExpressionLimits,
    /// One shared arithmetic budget across all reported cuts and a limb cap
    /// on exact ranks. The budget does not reset at each cut.
    pub exact: InvariantLimits,
}

impl Default for CertifiedPlanarRankLimits {
    fn default() -> Self {
        let limits = CertifiedGapLimits::default();
        Self {
            geometry: KappaMstLimits::default(),
            plan: limits.plan,
            exact: limits.exact,
        }
    }
}

/// A failed query. No incomplete report or uncertified estimate is returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum CertifiedPlanarRankError {
    /// A root site cannot be represented exactly as an i32 coordinate pair.
    NonIntegerSite { site: SiteId },
    /// The expression or its reachable plan was invalid or exceeded a limit.
    Circuit(CircuitError),
    /// The planar sweep rejected the placement or exhausted its budget.
    Geometry(KappaReferenceError),
    /// A checked exact-rank calculation exhausted a limit or failed.
    Exact(InvariantError),
    /// Outward arithmetic could not return a finite enclosure.
    Enclosure(EnclosureError),
}

impl fmt::Display for CertifiedPlanarRankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonIntegerSite { site } => {
                write!(f, "root site {} is not an exact i32 pair", site.index())
            }
            Self::Circuit(error) => write!(f, "invalid expression plan: {error}"),
            Self::Geometry(error) => write!(f, "planar sweep failed: {error}"),
            Self::Exact(error) => write!(f, "exact cut rank failed: {error}"),
            Self::Enclosure(error) => write!(f, "cut integral enclosure failed: {error}"),
        }
    }
}

impl std::error::Error for CertifiedPlanarRankError {}

impl From<CircuitError> for CertifiedPlanarRankError {
    fn from(error: CircuitError) -> Self {
        Self::Circuit(error)
    }
}

impl From<KappaReferenceError> for CertifiedPlanarRankError {
    fn from(error: KappaReferenceError) -> Self {
        Self::Geometry(error)
    }
}

impl From<InvariantError> for CertifiedPlanarRankError {
    fn from(error: InvariantError) -> Self {
        Self::Exact(error)
    }
}

impl From<EnclosureError> for CertifiedPlanarRankError {
    fn from(error: EnclosureError) -> Self {
        Self::Enclosure(error)
    }
}

/// One positive-mass planar cut in a complete certified report.
#[derive(Clone, Debug)]
pub struct CertifiedPlanarRankCut {
    /// Exact canonical mask and crossing witness, with a fixed-point
    /// enclosure of its mass under dθ dt / 2.
    pub geometry: KappaReferenceCut,
    /// The exact flattening rank on this cut.
    pub rank: ExactInvariant,
    /// Outward binary64 enclosure of the cut's mass.
    pub mass: Enclosure,
    /// Outward binary64 enclosure of the base-2 logarithm of `rank`.
    pub log2_rank: Enclosure,
    /// Outward enclosure of `mass × log2(rank)`.
    pub integrated_log_rank: Enclosure,
}

/// Complete certified integral at a fixed integer placement, not a spectral
/// cost, spectral-gap or optimal-placement certificate.
#[derive(Clone, Debug)]
pub struct CertifiedPlanarRankIntegral {
    /// Canonical root sites; bit i in each cut mask denotes `sites[i]`.
    pub sites: Vec<SiteId>,
    /// Complete-table rows in increasing canonical mask order.
    pub cuts: Vec<CertifiedPlanarRankCut>,
    /// Number of exact open angular cells.
    pub angular_cells: usize,
    /// Planar placement comparison factor in the sweep's fixed-point units.
    /// This diagnostic depends only on the sites.
    pub kappa: KappaInterval,
    /// Outward enclosure of the sum of all cut masses.
    pub total_cut_mass: Enclosure,
    /// Outward enclosure of the integral of log₂(flattening rank).
    pub integrated_log_cut_rank: Enclosure,
}

fn mass_enclosure(mass: KappaInterval) -> Result<Enclosure, EnclosureError> {
    let count = |n: u128| enclosed_limbs((0..4).rev().map(|j| (n >> (32 * j)) as u32));
    let units = Enclosure::from_bounds(
        count(mass.lower_units)?.lower(),
        count(mass.upper_units)?.upper(),
    )?;
    // The sweep denominator is a power of two, so this scale is exact.
    units.checked_mul(Enclosure::thin(1.0 / KAPPA_INTERVAL_DENOMINATOR as f64))
}

/// Certify the planar integral of log₂(flattening rank) at a structured root.
///
/// The sweep uses the root placement's exact integer coordinates. The root
/// must have 2–64 sites, and each of its stored coordinates must be exactly
/// representable as i32. Unused arena sites need not be integer. The entire
/// reachable structured expression grammar is supported, including counted
/// blocks and powers without copy expansion. The line measure is dθ dt / 2.
///
/// All combinatorial cut choices and ranks are exact. Masses, logarithms and
/// their integral use rigorous interval arithmetic. The returned κ is a
/// placement diagnostic; this routine does not certify the spectral cost.
///
/// # Errors
/// Returns a typed geometry, graph, coordinate, exact-work or enclosure
/// failure, with no partial result.
pub fn certified_planar_rank_integral(
    arena: &Arena,
    root: NodeId,
    limits: CertifiedPlanarRankLimits,
) -> Result<CertifiedPlanarRankIntegral, CertifiedPlanarRankError> {
    let root_sites = arena.placement_sites(arena.node(root)?.placement)?;
    let n = root_sites.len();
    if n < 2 {
        return Err(KappaReferenceError::TooFewSites.into());
    }
    if n > limits.geometry.max_sites.min(MAX_KAPPA_MST_SITES) {
        return Err(KappaReferenceError::BudgetExhausted { stage: "sites" }.into());
    }
    let points = root_sites
        .iter()
        .map(|&site| {
            let (x, y) = arena.points()[site.index()].coordinates();
            let integer = (x as i32, y as i32);
            if (f64::from(integer.0), f64::from(integer.1)) != (x, y) {
                return Err(CertifiedPlanarRankError::NonIntegerSite { site });
            }
            Ok(integer)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let plan = arena.plan_with_limits(&[root], limits.plan)?;
    let root_slot = plan.slot(root).expect("planned root");
    let sweep = planar_kappa_mst(&points, limits.geometry)?;
    let mut work = Work::new(limits.exact);
    let mut side = vec![false; n];
    let mut cuts = Vec::with_capacity(sweep.cuts.len());
    let mut total_cut_mass = Enclosure::thin(0.0);
    let mut integrated_log_cut_rank = Enclosure::thin(0.0);
    for geometry in sweep.cuts {
        work.charge(n + 1)?;
        for (i, flag) in side.iter_mut().enumerate() {
            *flag = geometry.side_mask & (1_u64 << i) != 0;
        }
        let mut profile = cut_profile(&plan, root_sites, &side, &mut work)?;
        let rank = profile.ranks.swap_remove(root_slot);
        let mass = mass_enclosure(geometry.measure)?;
        let log2_rank = rank_log(&rank)?;
        let integrated_log_rank = mass.checked_mul(log2_rank)?;
        total_cut_mass = total_cut_mass.checked_add(mass)?;
        integrated_log_cut_rank = integrated_log_cut_rank.checked_add(integrated_log_rank)?;
        cuts.push(CertifiedPlanarRankCut {
            geometry,
            rank,
            mass,
            log2_rank,
            integrated_log_rank,
        });
    }
    Ok(CertifiedPlanarRankIntegral {
        sites: root_sites.to_vec(),
        cuts,
        angular_cells: sweep.angular_cells,
        kappa: sweep.kappa,
        total_cut_mass,
        integrated_log_cut_rank,
    })
}
