//! Placement-aware spectral expressions for nonzero structured planar tensors.
//!
//! An [Arena] has distinct labeled sites and appends checked [Op] nodes.
//! Geometric coordinates are separate from site identity. This domain rejects
//! coincident sites rather than silently identifying local tensor factors.
//! Use an explicit [Op::Lift] before a full [Op::BlockSum] whenever a child
//! occupies fewer sites. Products use independent sitewise tensor factors,
//! including at shared sites; neither product nor lift contracts indices.
//!
//! The recurrence follows from the additive and multiplicative laws for
//! normalized compatible planar spectral functionals in
//! [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf), and the
//! diagonal half-perimeter formula. Evaluation is a binary64 estimate for
//! this structured class, not an arbitrary tensor-rank query or certificate.
//!
//! # Example
//!
//! A binary shared index over a distance of 5 costs 5. A full-block sum of
//! three independent copies has cost `5 * log2(2 * 3)`.
//!
//! ```
//! use tensor_geometry::Point;
//! use tensor_geometry::expression::{Arena, BlockTerm, CircuitError, Op};
//! use std::num::{NonZeroU32, NonZeroU128};
//!
//! # fn main() -> Result<(), CircuitError> {
//! let mut arena = Arena::new(vec![
//!     Point::new(0.0, 0.0).unwrap(),
//!     Point::new(3.0, 4.0).unwrap(),
//! ])?;
//! let place = arena.placement(&[arena.site(0)?, arena.site(1)?])?;
//! let bit = arena.push(place, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() })?;
//! let three = arena.push(place, Op::BlockSum { terms: vec![BlockTerm {
//!     child: bit, copies: NonZeroU128::new(3).unwrap()
//! }] })?;
//! let plan = arena.plan(&[bit, three, bit])?;
//! let estimates = plan.evaluate()?;
//! assert_eq!(estimates[0], 5.0);
//! assert!((estimates[1] - 5.0 * 6_f64.log2()).abs() < 1e-12);
//! assert_eq!(estimates[2], 5.0);
//! # Ok(())
//! # }
//! ```

mod arena;
#[path = "sensitivity/block_policy.rs"]
pub(crate) mod block_policy;
mod evaluation;
mod plan;

pub use arena::{Arena, BlockTerm, CircuitError, NodeId, NodeView, Op, PlacementId, SiteId};
pub use plan::{ExpressionLimits, ExpressionPlan, PlanResource};

mod exact;
pub use exact::{
    ExactInvariant, ExpressionInvariants, InvariantError, InvariantLimits, expression_cut_rank,
    expression_invariants, expression_support_count,
};

mod sensitivity;
pub use sensitivity::{
    CoordinateGradient, CoordinateSensitivityError, ExpressionSensitivity, FrozenPolicyTransfer,
    LogMagnitude, ScalarAdjoints, SensitivityError,
};

mod gap;
pub use gap::{
    RankProfileMismatch, SpectralGapCell, SpectralGapContribution, SpectralGapCut,
    SpectralGapDiagnostics, SpectralGapEquality, SpectralGapError, SpectralGapLimits,
    SpectralGapRefinement, spectral_gap_diagnostics,
};

mod minimum_rank;
pub use minimum_rank::{
    MinRankBounds, MinRankBoundsError, MinRankBoundsLimits, MinRankTreeEdge, MinRankWitness,
    TerminalMinRankBounds, expression_minimum_rank_between, expression_minimum_rank_bounds,
};

mod certified_gap;
pub use certified_gap::{
    CertifiedGapCut, CertifiedGapError, CertifiedGapLimits, CertifiedSmallCutMass,
    CertifiedTwoTermGap, certified_small_cut_mass, certified_two_term_gap,
};

mod certified_planar_rank;
pub use certified_planar_rank::{
    CertifiedPlanarRankCut, CertifiedPlanarRankError, CertifiedPlanarRankIntegral,
    CertifiedPlanarRankLimits, certified_planar_rank_integral,
};

mod anchored_certificate;
pub use anchored_certificate::{
    AnchoredCertificateError, AnchoredCertificateLimits, AnchoredNodeWitness,
    AnchoredWitnessComponent, CertificateArc, CertificateGroup, CertificateRational,
    MultiSiteSearchError, MultiSiteSearchOptions, MultiSiteSearchResult, MultiSiteSearchStop,
    PlacementDomain, PlacementReplayError, RationalAnchor, RationalFreeSite, SingleSiteSearchError,
    SingleSiteSearchOptions, SingleSiteSearchResult, SingleSiteSearchStop, VerifiedPlacementGap,
    search_anchored_multi_site_gap, search_anchored_single_site_gap, verify_anchored_lower_bound,
    verify_anchored_placement_gap,
};

pub use anchored_certificate::automatic_wire::{
    AutomaticWireLowerWitness, WireLowerWitnessError, WireLowerWitnessLimits,
    synthesize_two_anchor_wire_lower_witness,
};

pub mod placement_interchange;

mod laminar_rank;
pub use laminar_rank::{
    AutoLaminarMinRank, LaminarMinRank, LaminarMinRankError, LaminarMinRankLimits,
    expression_minimum_rank_almost_laminar, expression_minimum_rank_almost_laminar_auto,
    expression_minimum_rank_laminar,
};
